<?php
/*
 * Gets a local webDiplomacy dev install ready for playing against diplobot. Never served by the web server; run
 * with php from the webDiplomacy root, either by compose.yml's init service:
 *
 *   php /diplobot/tools/wd_init.php            (PLAYER_NAME / PLAYER_PASSWORD from the environment)
 *
 * or piped into the php-fpm container by `diplobot local setup` / `diplobot local player`:
 *
 *   docker exec -i -w /application <php-fpm> php -- '{"player": {"name": "...", "password": "..."}}' < wd_init.php
 *
 * It waits for the install to finish (php-fpm's entrypoint loads the database on first start), then:
 *  - lets the gamemaster process games: on a fresh install, or after the stack has been down for a while, it
 *    refuses to until an admin clicks "Continue processing now" (wD_Misc.LastProcessTime)
 *  - fills wD_VariantInfo for the bot variants. A fresh install leaves it empty, and botgamecreate.php reads a
 *    variant's country count from it, so until then every country but "Random" is "an invalid country ID"
 *  - if a player is given, creates that account (or resets its password) and makes it an admin and moderator,
 *    which also lifts botgamecreate.php's three-bot-games limit
 * Prints progress, and "OK" last when everything worked.
 */
define('IN_CODE', true);
chdir('/application');
require_once('config.php');

// webDiplomacy's error handler prints an error page and exits with status 0, which would let compose start the bots
// on a half-done setup; anything that ends without reaching "OK" exits 1 instead
$done = false;
register_shutdown_function(function () use (&$done) { if( !$done ) exit(1); });

$args = json_decode($argv[1] ?? '', true);
if( !is_array($args) ) $args = array();
if( !isset($args['player']) && getenv('PLAYER_NAME') )
	$args['player'] = array('name' => getenv('PLAYER_NAME'), 'password' => (string)getenv('PLAYER_PASSWORD'));
$wait = intval($args['waitSeconds'] ?? 1800);

// ------------------------------------------------------------------ wait for the install
function installReady()
{
	$entry = @file_get_contents('/application/gamemaster-entrypoint.txt');
	if( $entry === false || !preg_match('/^READY/m', $entry) ) return false;
	mysqli_report(MYSQLI_REPORT_OFF);
	$db = @mysqli_connect(Config::$database_socket, Config::$database_username, Config::$database_password,
		Config::$database_name);
	if( !$db ) return false;
	$ok = @mysqli_query($db, "SELECT value FROM wD_Misc WHERE name = 'Version'");
	$ok = $ok && mysqli_num_rows($ok) > 0;
	mysqli_close($db);
	return $ok;
}
$start = time();
$said = false;
while( !installReady() )
{
	if( time() - $start > $wait )
	{
		fwrite(STDERR, "webDiplomacy's install didn't finish within {$wait}s; see gamemaster-entrypoint.txt\n");
		exit(1);
	}
	// (to stderr: header.php sends HTTP headers, which PHP refuses once anything has gone to stdout)
	if( !$said ) { fwrite(STDERR, "Waiting for webDiplomacy to finish installing (a few minutes on the first run)...\n"); $said = true; }
	sleep(3);
}

define('AJAX', true); // header.php skips the session / cookie log-on for AJAX requests
require_once('header.php');
global $DB;

try
{
	$DB->sql_put("BEGIN");

	$DB->sql_put("UPDATE wD_Misc SET value = UNIX_TIMESTAMP() WHERE name = 'LastProcessTime'");
	print "Game processing enabled\n";

	$q = function ($s) use ($DB) { return "'".$DB->escape((string)$s)."'"; };
	foreach( libVariant::botVariantIDs() as $id )
	{
		$V = libVariant::loadFromVariantID($id);
		$DB->sql_put("DELETE FROM wD_VariantInfo WHERE variantID = ".intval($id));
		$DB->sql_put("INSERT INTO wD_VariantInfo (variantID, mapID, supplyCenterTarget, supplyCenterCount, countryCount, "
			."name, fullName, description, author, countriesList) VALUES (".intval($id).", ".intval($V->mapID).", "
			.intval($V->supplyCenterTarget).", ".intval($V->supplyCenterCount).", ".count($V->countries).", "
			.$q($V->name).", ".$q($V->fullName).", ".$q($V->description).", ".$q($V->author).", "
			.$q(implode(',', $V->countries)).")");
	}
	print "Variant info filled for variants ".implode(', ', libVariant::botVariantIDs())."\n";

	if( !empty($args['player']['name']) )
	{
		$name = $args['player']['name'];
		$password = (string)($args['player']['password'] ?? '');
		if( !preg_match('/^[A-Za-z0-9_]{1,30}$/', $name) ) throw new Exception("Bad player name '$name'");
		if( strlen($password) < 1 ) throw new Exception("No password given for $name");
		$hash = libAuth::pass_Hash($password);
		$DB->sql_put("INSERT IGNORE INTO wD_Users (username, email, type, timeJoined, timeLastSessionEnded, password) "
			."VALUES (".$q($name).", ".$q($name.'@diplobot.local').", 'User', UNIX_TIMESTAMP(), UNIX_TIMESTAMP(), UNHEX('".$hash."'))");
		$DB->sql_put("UPDATE wD_Users SET password = UNHEX('".$hash."'), "
			."type = IF(FIND_IN_SET('Admin', type), type, CONCAT(type, ',Moderator,Admin')) WHERE username = ".$q($name));
		list($uid) = $DB->sql_row("SELECT id FROM wD_Users WHERE username = ".$q($name));
		print "Account $name (userID $uid) ready, an admin\n";
	}

	$DB->sql_put("COMMIT");
	print "OK\n";
	$done = true;
}
catch( Exception $e )
{
	$DB->sql_put("ROLLBACK");
	print "Failed: ".$e->getMessage()."\n";
	exit(1);
}

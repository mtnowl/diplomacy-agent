<?php
/*
 * Dev helper for a local webDiplomacy docker stack. It is piped into the php-fpm container by
 * `diplobot local create-game` (see diplobot/local.py), never served by the web server:
 *
 *   docker exec -i -w /application webdiplomacy-php-fpm-1 php -- '<json>' < tools/wd_local.php
 *
 * It creates a game the way botgamecreate.php does (processGame::create + processMember::create) for a
 * given list of users, then asks the gamemaster to start it straight away. Prints one line of JSON.
 *
 * Input JSON: {"name": "...", "variantID": 1, "phaseMinutes": 1440, "press": "Regular",
 *              "playerTypes": "MemberVsBots", "members": [{"userID": 12, "countryID": 0}, ...]}
 */
define('IN_CODE', true);
define('AJAX', true); // header.php skips the session / cookie log-on for AJAX requests

chdir('/application');
require_once('config.php');
require_once('header.php');
require_once(l_r('gamemaster/game.php'));

global $DB, $User, $Game, $Redis;

$args = json_decode($argv[1] ?? '', true);
if( !is_array($args) || empty($args['members']) )
{
	print json_encode(array('ok' => false, 'error' => 'Expected a JSON argument with a members list'))."\n";
	exit(1);
}

$name = $DB->escape(substr($args['name'] ?? 'diplobot test', 0, 50));
$variantID = intval($args['variantID'] ?? 1);
$phaseMinutes = intval($args['phaseMinutes'] ?? 24*60);
// MemberVsBots games are force-drawn as soon as only bots are left playing (processGame::process), so a game
// of bots only has to be a plain Members game
$playerTypes = in_array($args['playerTypes'] ?? 'MemberVsBots', array('Members', 'Mixed', 'MemberVsBots')) ? $args['playerTypes'] : 'MemberVsBots';
$press = in_array($args['press'] ?? 'Regular', array('Regular', 'PublicPressOnly', 'NoPress', 'RulebookPress')) ? $args['press'] : 'Regular';

try
{
	$DB->sql_put("BEGIN");
	$Game = processGame::create($variantID, $name, '', 5, 'Unranked', $phaseMinutes, -1, $phaseMinutes, -1, 60,
		'No', $press, 'Normal', 'draw-votes-public', 0, 4, $playerTypes);

	foreach( $args['members'] as $member )
	{
		// makeBet() reads the global $User for its points check
		$User = new User(intval($member['userID']));
		processMember::create(intval($member['userID']), 5, intval($member['countryID'] ?? 0));
	}

	$DB->sql_put('UPDATE wD_Games SET processTime = '.time().' WHERE id = '.$Game->id);
	$DB->sql_put("COMMIT");
	$Redis->append('processHint', ','.$Game->id);

	print json_encode(array('ok' => true, 'gameID' => intval($Game->id), 'name' => $Game->name))."\n";
}
catch(Exception $e)
{
	$DB->sql_put("ROLLBACK");
	print json_encode(array('ok' => false, 'error' => $e->getMessage()))."\n";
	exit(1);
}
